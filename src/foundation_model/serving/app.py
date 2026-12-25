"""FastAPI application: OpenAI-compatible endpoints over a local :class:`InferenceRuntime`.

Endpoints: ``GET /health``, ``GET /v1/models``, ``GET /v1/status``, ``POST /v1/tokenize``,
``POST /v1/detokenize``, ``POST /v1/completions``, ``POST /v1/chat/completions`` (both with
``stream: true`` server-sent events).  Nothing here calls an external AI API.

Every generation response carries ``fm_metadata`` with the weights status, so output of a
random-weights model is always labelled as such.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.types import Message as ASGIMessage

from foundation_model.conversation.messages import Message, validate_conversation
from foundation_model.core.errors import (
    ConfigError,
    ContextLengthError,
    FoundationModelError,
    GenerationMemoryError,
    ModelNotLoadedError,
    ResourceLimitError,
    TokenizerInputError,
)
from foundation_model.core.identity import matches_served_model
from foundation_model.core.metadata import __version__
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.stopping import FinishReason
from foundation_model.generation.streaming import StreamChunk
from foundation_model.runtime.inference import NOT_LOADED_MESSAGE, InferenceRuntime
from foundation_model.safety.json_output import JsonStreamingRedactor, redact_json_text
from foundation_model.safety.validators import (
    OutputPolicy,
    StreamingRedactor,
    validate_input_text,
    validate_output_text,
)
from foundation_model.serving.schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    DetokenizeRequest,
    TokenizeRequest,
    reasoning_refusal,
)
from foundation_model.serving.settings import ServerSettings


class APIError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.kind, self.code = status, message, kind, code


def _error_body(message: str, kind: str, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "code": code}}


# --------------------------------------------------------------------------------------
# ASGI middleware
# --------------------------------------------------------------------------------------


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` (checks Content-Length and the stream)."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > self.max_bytes):
            await self._reject(send)
            return
        received = 0
        started = False

        async def limited_receive() -> ASGIMessage:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: ASGIMessage) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not started:
                await self._reject(send)

    async def _reject(self, send: Send) -> None:
        body = json.dumps(_error_body(f"request body exceeds {self.max_bytes} bytes", "invalid_request_error",
                                      "request_too_large")).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def host_header_name(value: str) -> str:
    """The host part of a ``Host`` header, lower-cased (``"[::1]:8000"`` -> ``"[::1]"``)."""
    value = value.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else ""
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


class HostHeaderMiddleware:
    """Answer only requests whose ``Host`` header names an allowed host (DNS-rebinding defence)."""

    def __init__(self, app: ASGIApp, allowed_hosts: list[str]) -> None:
        self.app = app
        self.allowed = {h.lower() for h in allowed_hosts}
        self.allow_any = "*" in self.allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.allow_any or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        raw = dict(scope.get("headers") or []).get(b"host", b"")
        if host_header_name(raw.decode("latin-1")) in self.allowed:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps(_error_body("host header not allowed (see allowed_hosts in the server settings)",
                                      "invalid_request_error", "invalid_host")).encode()
        await send({"type": "http.response.start", "status": 400,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                    "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


class SecurityHeadersMiddleware:
    """Put :data:`SECURITY_HEADERS` on every HTTP response that passes through, once each (a header
    of the same name that a route set is replaced).  Add it after every middleware that writes
    refusals itself (an unknown host, a body over the limit), so it wraps them; one that only
    watches answers, such as the Asble server's status counter, may wrap it.  Starlette
    answers unexpected errors outside all middleware, so that handler adds the headers itself."""

    HEADERS = tuple((name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in SECURITY_HEADERS.items())
    NAMES = frozenset(name for name, _value in HEADERS)

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: ASGIMessage) -> None:
            if message["type"] == "http.response.start":
                message = dict(message)
                kept = [(k, v) for k, v in message.get("headers", []) if bytes(k).lower() not in self.NAMES]
                message["headers"] = [*kept, *self.HEADERS]
            await send(message)

        await self.app(scope, receive, send_with_headers if scope["type"] == "http" else send)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

_FINISH = {
    FinishReason.STOP: "stop",
    FinishReason.LENGTH: "length",
    FinishReason.CONTEXT_LENGTH: "length",
    FinishReason.TIME_LIMIT: "length",
}


def _finish(reason: Any) -> str | None:
    if reason is None:
        return None
    return _FINISH.get(FinishReason(reason), "stop")


def _stream_events(
    factory: Callable[[], Iterator[StreamChunk]],
    render: Callable[[StreamChunk], list[dict[str, Any]]],
    on_close: Callable[[], None],
) -> AsyncIterator[str]:
    """Run a blocking token stream in a worker thread and relay it as SSE.

    When the client disconnects, the worker stops after the current token and closes the
    generator (releasing the model lock).
    """

    async def events() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop = threading.Event()

        def put(item: tuple[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # event loop closed (shutdown)
                stop.set()

        def worker() -> None:
            try:
                gen = factory()
                try:
                    for chunk in gen:
                        put(("chunk", chunk))
                        if stop.is_set():
                            break
                finally:
                    close = getattr(gen, "close", None)  # generators: release the decode session
                    if callable(close):
                        close()
            except Exception as exc:  # noqa: BLE001 - reported to the client as an SSE error event
                put(("error", exc))
            finally:
                put(("end", None))

        thread = threading.Thread(target=worker, name="fm-stream", daemon=True)
        thread.start()
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "chunk":
                    for event in render(payload):
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                elif kind == "error":
                    _status, message, etype = _classify(payload)
                    yield f"data: {json.dumps(_error_body(message, etype))}\n\n"
                    break
                else:
                    break
            yield "data: [DONE]\n\n"
        finally:
            stop.set()
            on_close()

    return events()


def _classify(exc: BaseException) -> tuple[int, str, str]:
    if isinstance(exc, APIError):
        return exc.status, exc.message, exc.kind
    if isinstance(exc, ModelNotLoadedError):
        return 503, str(exc), "model_not_loaded"
    if isinstance(exc, GenerationMemoryError):
        return 503, str(exc), "out_of_memory"
    if isinstance(exc, ResourceLimitError):
        return 429, str(exc), "resource_limit"
    if isinstance(exc, ContextLengthError):
        return 400, str(exc), "context_length_exceeded"
    if isinstance(exc, (ConfigError, TokenizerInputError, ValueError)):
        return 400, str(exc), "invalid_request_error"
    if isinstance(exc, FoundationModelError):
        return 500, str(exc), "server_error"
    return 500, "internal server error", "server_error"


# --------------------------------------------------------------------------------------
# Application factory
# --------------------------------------------------------------------------------------


def create_app(runtime: InferenceRuntime, settings: ServerSettings | None = None) -> FastAPI:
    settings = settings or ServerSettings()
    settings.validate()
    api_key = settings.api_key()  # captured once; changing the env later has no effect
    auth_required = settings.auth_required
    started = int(time.time())
    active = {"requests": 0}

    app = FastAPI(
        title="Foundation Model — local inference API",
        version=__version__,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.runtime = runtime
    app.state.settings = settings

    if settings.allowed_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["GET", "POST"],
                           allow_headers=["authorization", "content-type"])
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(HostHeaderMiddleware, allowed_hosts=settings.effective_allowed_hosts())
    app.add_middleware(SecurityHeadersMiddleware)  # outermost: its headers reach every refusal too

    # ---------------------------------------------------------------- errors
    @app.exception_handler(APIError)
    async def _api_error(_request: Request, exc: APIError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
        return JSONResponse(_error_body(exc.message, exc.kind, exc.code), status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()[:10])
        return JSONResponse(_error_body(f"invalid request: {details}", "invalid_request_error"), status_code=400)

    @app.exception_handler(FoundationModelError)
    async def _fm_error(_request: Request, exc: FoundationModelError) -> JSONResponse:
        status, message, kind = _classify(exc)
        return JSONResponse(_error_body(message, kind), status_code=status)

    @app.exception_handler(Exception)
    async def _unexpected(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(_error_body("internal server error", "server_error"), status_code=500,
                            headers=SECURITY_HEADERS)  # sent outside the middleware

    # ---------------------------------------------------------------- dependencies
    def require_auth(request: Request) -> None:
        if not auth_required:
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not api_key or not hmac.compare_digest(token.strip().encode(), api_key.encode()):
            raise APIError(401, "missing or invalid API key", "authentication_error", "invalid_api_key")

    def metadata() -> dict[str, Any]:
        status = runtime.status()
        return {"weights_status": status.weights_status, "weights_trained": status.weights_trained,
                "warning": status.warning, "model_loaded": status.model_loaded}

    def check_model(requested: str | None) -> None:
        if not runtime.model_loaded:
            raise APIError(503, NOT_LOADED_MESSAGE, "model_not_loaded", "model_not_loaded")
        # The exact served id (e.g. asble-small) or the family name alone (Asble) selects the model.
        if requested is not None and not matches_served_model(requested, runtime.model_name or ""):
            raise APIError(404, f"model {requested!r} is not served here (serving {runtime.model_name!r})",
                           "invalid_request_error", "model_not_found")

    def check_text(text: str, what: str) -> None:
        if len(text) > settings.max_prompt_chars:
            raise APIError(400, f"{what} exceeds {settings.max_prompt_chars} characters", code="input_too_long")
        report = validate_input_text(text, max_chars=settings.max_prompt_chars)
        if not report.ok:
            raise APIError(400, f"{what} rejected: " + "; ".join(f.detail for f in report.findings if f.severity == "high"))

    def generation_config(req: Any, max_new: int | None) -> GenerationConfig:
        problems = req.unsupported()
        if problems:
            raise APIError(400, "; ".join(problems), code="unsupported_parameter")
        max_new = settings.default_max_new_tokens if max_new is None else max_new
        if max_new > settings.max_new_tokens_limit:
            raise APIError(400, f"max_tokens exceeds the server limit of {settings.max_new_tokens_limit}")
        return GenerationConfig(
            max_new_tokens=max_new,
            do_sample=req.temperature > 0,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            presence_penalty=req.presence_penalty,
            frequency_penalty=req.frequency_penalty,
            stop_sequences=req.stop_list(),
            seed=req.seed,
            max_time_seconds=settings.generation_time_limit_seconds,
        ).validate()

    def check_context(ids_len: int, max_new: int) -> None:
        limit = runtime.max_seq_len
        if limit is not None and ids_len >= limit:
            raise APIError(400, f"prompt has {ids_len} tokens; the model's context is {limit}", code="context_length_exceeded")

    def admit() -> None:
        if active["requests"] >= settings.max_concurrent_requests:
            raise APIError(429, "too many concurrent requests; try again later", "resource_limit", "rate_limited")
        active["requests"] += 1

    def release() -> None:
        active["requests"] = max(active["requests"] - 1, 0)

    def envelope(kind: str, prefix: str) -> dict[str, Any]:
        return {"id": f"{prefix}-{uuid.uuid4().hex}", "object": kind, "created": int(time.time()),
                "model": runtime.model_name, "system_fingerprint": f"fm-{(runtime.config_sha256 or 'none')[:12]}"}

    # ---------------------------------------------------------------- routes
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", **metadata()}

    @app.get("/v1/models", dependencies=[Depends(require_auth)])
    async def models() -> dict[str, Any]:
        status = runtime.status()
        data = []
        if status.model_loaded:
            data.append({"id": runtime.model_name, "object": "model", "created": started, "owned_by": "local",
                         "fm_metadata": status.to_dict()})
        return {"object": "list", "data": data, "fm_metadata": metadata()}

    @app.get("/v1/status", dependencies=[Depends(require_auth)])
    async def status() -> dict[str, Any]:
        limits = {k: getattr(settings, k) for k in ("max_request_bytes", "max_prompt_chars", "max_new_tokens_limit",
                                                    "max_batch_prompts", "max_messages", "max_concurrent_requests",
                                                    "generation_time_limit_seconds")}
        return {"runtime": runtime.status().to_dict(), "server": {"version": __version__, "auth_required": auth_required,
                                                                  "limits": limits}}

    @app.post("/v1/tokenize", dependencies=[Depends(require_auth)])
    async def tokenize(req: TokenizeRequest) -> dict[str, Any]:
        check_text(req.text, "text")
        ids = runtime.tokenize(req.text) if req.add_special_tokens else runtime.tokenize(req.text, add_bos=False, add_eos=False)
        return {"tokens": ids, "count": len(ids), "tokenizer": runtime.tokenizer.name, "max_model_len": runtime.max_seq_len}

    @app.post("/v1/detokenize", dependencies=[Depends(require_auth)])
    async def detokenize(req: DetokenizeRequest) -> dict[str, Any]:
        if len(req.tokens) > settings.max_prompt_chars:
            raise APIError(400, "too many tokens")
        runtime.tokenizer.validate_ids(req.tokens)
        return {"text": runtime.detokenize(req.tokens, skip_special=req.skip_special_tokens)}

    @app.post("/v1/completions", dependencies=[Depends(require_auth)], response_model=None)
    async def completions(req: CompletionRequest) -> Any:
        check_model(req.model)
        prompts = req.prompts()
        if not prompts or len(prompts) > settings.max_batch_prompts:
            raise APIError(400, f"prompt must contain 1..{settings.max_batch_prompts} strings")
        for p in prompts:
            check_text(p, "prompt")
        config = generation_config(req, req.max_tokens)
        for p in prompts:
            check_context(len(runtime.tokenize(p)), config.max_new_tokens)
        if req.stream:
            if len(prompts) != 1:
                raise APIError(400, "streaming supports a single prompt")
            head = envelope("text_completion", "cmpl")
            redactor = StreamingRedactor(OutputPolicy())

            def render(chunk: StreamChunk) -> list[dict[str, Any]]:
                text = redactor.push(chunk.text)
                if chunk.finish_reason is not None:
                    text += redactor.flush()
                if not text and chunk.finish_reason is None and not chunk.warning:
                    return []  # text held back for output scanning
                event = {**head, "choices": [{"index": 0, "text": text, "logprobs": None,
                                               "finish_reason": _finish(chunk.finish_reason)}]}
                if chunk.warning:
                    event["fm_metadata"] = metadata()
                if chunk.finish_reason is not None:
                    event["usage"] = {"prompt_tokens": chunk.prompt_tokens, "completion_tokens": chunk.completion_tokens,
                                      "total_tokens": chunk.prompt_tokens + chunk.completion_tokens}
                    event["fm_metadata"] = {**metadata(), "output_findings": len(redactor.findings)}
                return [event]

            admit()
            return StreamingResponse(_stream_events(lambda: runtime.stream_completion(prompts[0], config), render, release),
                                     media_type="text/event-stream")
        admit()
        try:
            results = await run_in_threadpool(runtime.complete, prompts, config)
        finally:
            release()
        choices, prompt_tokens, completion_tokens = [], 0, 0
        policy = OutputPolicy()
        redactions = 0
        for i, r in enumerate(results):
            checked = validate_output_text(r.text, policy)
            redactions += len(checked.findings)
            choices.append({"index": i, "text": checked.text if checked.text is not None else r.text, "logprobs": None,
                            "finish_reason": _finish(r.finish_reason)})
            prompt_tokens += r.prompt_tokens
            completion_tokens += r.completion_tokens
        return {**envelope("text_completion", "cmpl"), "choices": choices,
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens},
                "fm_metadata": {**metadata(), "finish_details": [r.finish_reason.value for r in results],
                                "output_findings": redactions}}

    @app.post("/v1/chat/completions", dependencies=[Depends(require_auth)], response_model=None)
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        check_model(req.model)
        if req.tools:  # refused, never ignored: this server has no way to give the model tools
            raise APIError(400, "tools are not taken by this single-model server; the Asble server (asble server start) "
                                "describes tools to models trained to call them and returns their calls",
                           code="unsupported_parameter")
        if not req.messages or len(req.messages) > settings.max_messages:
            raise APIError(400, f"messages must contain 1..{settings.max_messages} entries")
        messages = validate_conversation([Message.from_dict(m.model_dump(exclude_none=True)) for m in req.messages])
        for m in messages:
            check_text(m.content, f"{m.role} message")
        config = generation_config(req, req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens)
        json_mode, think = req.json_mode(), None
        if json_mode:  # the answer can only be one JSON object (generation/json_mode.py)
            problem = req.json_mode_problem()
            if problem:
                raise APIError(400, problem)
            if getattr(runtime.template, "thinking", "none") == "always":
                raise APIError(400, reasoning_refusal(runtime.model_name or "this model"), code="unsupported_parameter")
            config, think = config.updated(json_object=True), False  # a hybrid model answers without reasoning
        if req.stream:
            head = envelope("chat.completion.chunk", "chatcmpl")
            first = {"sent": False}
            redactor: StreamingRedactor | JsonStreamingRedactor = (
                JsonStreamingRedactor(OutputPolicy()) if json_mode else StreamingRedactor(OutputPolicy()))

            def render(chunk: StreamChunk) -> list[dict[str, Any]]:
                events = []
                if not first["sent"]:
                    first["sent"] = True
                    events.append({**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                                        "finish_reason": None}], "fm_metadata": metadata()})
                text = redactor.push(chunk.text)
                if chunk.finish_reason is not None:
                    text += redactor.flush()
                if text or chunk.finish_reason is not None:
                    delta = {"content": text} if text else {}
                    event = {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": _finish(chunk.finish_reason)}]}
                    if chunk.finish_reason is not None:
                        event["usage"] = {"prompt_tokens": chunk.prompt_tokens, "completion_tokens": chunk.completion_tokens,
                                          "total_tokens": chunk.prompt_tokens + chunk.completion_tokens}
                        event["fm_metadata"] = {**metadata(), "output_findings": len(redactor.findings)}
                    events.append(event)
                return events

            admit()
            return StreamingResponse(_stream_events(lambda: runtime.stream_chat(messages, config, think=think), render,
                                                    release),
                                     media_type="text/event-stream")
        admit()
        try:
            result = await run_in_threadpool(runtime.chat, messages, config, think=think)
        finally:
            release()
        if json_mode:  # redacted inside the JSON's strings, so it stays JSON
            content, findings = redact_json_text(result.message.content, OutputPolicy())
        else:
            checked = validate_output_text(result.message.content, OutputPolicy())
            content = checked.text if checked.text is not None else result.message.content
            findings = checked.findings
        message: dict[str, Any] = {"role": "assistant", "content": content}
        finish = _finish(result.generation.finish_reason)
        if result.message.tool_calls:
            message["tool_calls"] = [call.to_dict() for call in result.message.tool_calls]
            message["content"] = content or None
            finish = "tool_calls"
        gen = result.generation
        return {**envelope("chat.completion", "chatcmpl"),
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens,
                          "total_tokens": gen.prompt_tokens + gen.completion_tokens},
                "fm_metadata": {**metadata(), "finish_detail": gen.finish_reason.value,
                                "context": {"dropped_messages": result.fit.dropped_messages,
                                            "truncated_last_message": result.fit.truncated_last_message},
                                "parse_errors": result.parsed.parse_errors, "output_findings": len(findings)}}

    return app
