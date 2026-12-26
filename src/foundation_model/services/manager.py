"""The model manager: at most one model in memory, loaded only after checking free memory.

Requests use the model through :meth:`ModelManager.use`, which holds the manager's lock for the
whole request.  A two-core CPU writes one answer at a time anyway, so requests take turns, and a
model is never swapped while another request is using it.  Loading a different model unloads the
current one first, so two models are never held at once.  When the lock is not free within
``wait_seconds`` the request is refused as busy rather than queued without limit.

With ``idle_unload_seconds`` set, a model nobody has used for that long is unloaded, to give its
memory back to the machine's other programs; the next request loads it again.  It is never
unloaded while a request is using it or waiting for it.
"""

from __future__ import annotations

import contextlib
import gc
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from foundation_model.app.store import InstalledModel, Store
from foundation_model.app.system import RUNTIME_OVERHEAD_BYTES, Machine, machine, memory_needed
from foundation_model.services.paths import PlatformError

__all__ = ["LOAD_LIMIT", "STOPPING_MESSAGE", "Busy", "ModelManager", "NotEnoughMemory", "NullScreen", "Stopping",
           "model_memory_needed"]

GIB = 1024**3
LOAD_LIMIT = 0.9  # a model is loaded only if it needs at most this share of the memory that is free


def model_memory_needed(installed: InstalledModel, context: int) -> int:
    """Estimated bytes to chat with ``installed`` with ``context`` tokens of history.

    From the catalog's figures for its precision when the catalog has them, else from the size of
    its weights; the same estimate decides whether the server loads it.
    """
    entry = installed.catalog
    if entry is not None and installed.precision in entry.weights_bytes:
        return memory_needed(entry, installed.precision, context)
    return int(installed.weights_bytes * 1.15) + RUNTIME_OVERHEAD_BYTES


class Busy(PlatformError):
    """Every slot is taken; try again later (HTTP 429)."""


class NotEnoughMemory(PlatformError):
    """The model does not fit in the memory that is free now (HTTP 503)."""


STOPPING_MESSAGE = ("the server is stopping (a restart or an update), so this request was ended; send it again "
                    "in a minute")
STOP_POLL_SECONDS = 0.25  # how often a waiting request looks whether the server is stopping


class Stopping(PlatformError):
    """The server is stopping: no model is lent or loaded any more (HTTP 503, ``server_stopping``)."""

    def __init__(self, message: str = STOPPING_MESSAGE) -> None:
        super().__init__(message)


class NullScreen:
    """What :func:`foundation_model.app.chat.load_model` needs from a screen, for a server."""

    @contextlib.contextmanager
    def status(self, _text: str) -> Iterator[None]:
        yield


@dataclass
class _Loaded:
    name: str
    path: str
    adapter: bool
    model: Any  # app.chat.LoadedModel
    loaded_at: float
    load_seconds: float
    native_context: int | None  # the longest context the model itself supports


class ModelManager:
    def __init__(self, store: Store, *, threads: int = 0, wait_seconds: float = 300.0, headroom: float = LOAD_LIMIT,
                 host: Callable[[], Machine] = machine, loader: Callable[..., Any] | None = None,
                 on_event: Callable[..., None] | None = None, idle_unload_seconds: float = 0.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store = store
        self.threads = threads
        self.wait_seconds = wait_seconds
        self.headroom = headroom
        self.host = host
        self._loader = loader
        self.on_event = on_event or (lambda *_a, **_k: None)
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))  # 0: keep the model loaded
        self._clock = clock
        self._lock = threading.Lock()  # held by the request using the model
        self._state = threading.Lock()  # guards the fields below
        self._current: _Loaded | None = None
        self._loading: str | None = None  # the model being loaded now
        self._last_used = clock()  # when the last request finished, or the model was loaded
        self.waiting = 0
        self.peak_waiting = 0  # the most requests that waited at once since the start
        self.max_waiting = 16
        self.requests_served = 0
        self.last_load: dict[str, Any] | None = None  # kept after an unload: how long the last load took
        self.stopping = threading.Event()  # set when the server stops: requests give up, nothing more is loaded

    # ------------------------------------------------------------------ state
    @property
    def current(self) -> _Loaded | None:
        return self._current

    def status(self) -> dict[str, Any]:
        with self._state:
            current = self._current
            data: dict[str, Any] = {"loaded": current is not None, "loading": self._loading is not None,
                                    "waiting": self.waiting, "peak_waiting": self.peak_waiting,
                                    "max_waiting": self.max_waiting, "busy": self._lock.locked(),
                                    "requests_served": self.requests_served,
                                    "idle_unload_seconds": self.idle_unload_seconds,
                                    "last_load": dict(self.last_load) if self.last_load else None}
            if current is not None:
                data["idle_seconds"] = round(max(0.0, self._clock() - self._last_used), 1)
        if current is not None:
            model = current.model
            data.update(model=current.name, adapter=bool(model.adapter), precision=model.precision,
                        context=getattr(model.runtime, "max_seq_len", None), native_context=current.native_context,
                        weights_bytes=model.weights_bytes, loaded_at=time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(current.loaded_at)), load_seconds=round(current.load_seconds, 1))
        return data

    def ready(self) -> tuple[bool, bool]:
        """``(ready, loading)``: ready when a model is loaded and no other is being loaded."""
        with self._state:
            loading = self._loading is not None
            return self._current is not None and not loading, loading

    # ------------------------------------------------------------------ memory
    def memory_check(self, installed: InstalledModel, context: int) -> tuple[int, int]:
        """``(needed, available)`` bytes; available counts the memory the current model would free."""
        needed = model_memory_needed(installed, context)
        host = self.host()
        available = host.memory_available
        current = self._current
        if current is not None:
            available += int(current.model.weights_bytes)
        return needed, available

    # ------------------------------------------------------------------ loading
    def _load(self, installed: InstalledModel, *, adapter: bool, context: int) -> _Loaded:
        needed, available = self.memory_check(installed, context)
        if available > 0 and needed > available * self.headroom:
            raise NotEnoughMemory(
                f"{installed.name} ({installed.precision}) needs about {needed / GIB:.1f} GiB with a {context}-token "
                f"context, and {available / GIB:.1f} GiB is free; use a smaller profile or precision, or a shorter context")
        self._unload_locked()
        with self._state:
            self._loading = installed.name
        try:
            if self._loader is not None:
                started = time.monotonic()
                model = self._loader(installed, adapter=adapter, context=context)
            else:
                from foundation_model.app.chat import ChatOptions, load_model

                options = ChatOptions(no_adapter=not adapter, context=context, threads=self.threads)
                started = time.monotonic()
                model = load_model(self.store, installed, options, NullScreen())
            native = getattr(getattr(model, "runtime", None), "max_seq_len", None)
            loaded = _Loaded(name=installed.name, path=str(installed.path), adapter=adapter, model=model,
                             loaded_at=time.time(), load_seconds=time.monotonic() - started,
                             native_context=int(native) if native else None)
            with self._state:
                self._current = loaded
                self._last_used = self._clock()
                self.last_load = {"model": installed.name, "precision": installed.precision, "adapter": adapter,
                                  "seconds": round(loaded.load_seconds, 1),
                                  "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(loaded.loaded_at))}
        finally:
            with self._state:
                self._loading = None
        self.on_event("model_loaded", model=installed.name, adapter=bool(getattr(model, "adapter", None)),
                      precision=installed.precision, seconds=round(loaded.load_seconds, 1))
        return loaded

    def _unload_locked(self, **event: Any) -> None:
        with self._state:
            current, self._current = self._current, None
        if current is not None:
            self.on_event("model_unloaded", model=current.name, **event)
            del current
            gc.collect()

    @contextlib.contextmanager
    def use(self, installed: InstalledModel, *, adapter: bool, context: int) -> Iterator[Any]:
        """Hold the model (loading it first if needed) for one request.  A request that finds it in
        use waits, and is counted in ``waiting``, for up to ``wait_seconds``.  Once the server is
        stopping (``stopping``), requests that wait give up and none is lent the model any more:
        :class:`Stopping`."""
        if self.stopping.is_set():
            raise Stopping()
        if not self._lock.acquire(blocking=False):
            with self._state:
                if self.waiting >= self.max_waiting:
                    raise Busy("the server is busy: too many requests are waiting; try again shortly")
                self.waiting += 1
                self.peak_waiting = max(self.peak_waiting, self.waiting)
            try:
                deadline = time.monotonic() + self.wait_seconds
                acquired = False
                while not acquired and not self.stopping.is_set():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    acquired = self._lock.acquire(timeout=min(left, STOP_POLL_SECONDS))
            finally:
                with self._state:
                    self.waiting -= 1
            if not acquired:
                if self.stopping.is_set():
                    raise Stopping()
                raise Busy(f"the model was busy for {self.wait_seconds:.0f} s; try again shortly")
        if self.stopping.is_set():  # it may have come while this request waited: lend nothing, load nothing
            self._lock.release()
            raise Stopping()
        try:
            current = self._current
            if current is None or current.path != str(installed.path) or current.adapter != adapter:
                current = self._load(installed, adapter=adapter, context=context)
            # Never more than the model supports: a longer context only means the conversation is
            # cut later, and for models with learned positions it would not work at all.
            native = current.native_context
            current.model.runtime.max_seq_len = min(context, native) if native else context
            yield current.model
            with self._state:
                self.requests_served += 1
        finally:
            with self._state:
                self._last_used = self._clock()
            self._lock.release()

    def preload(self, installed: InstalledModel, *, adapter: bool, context: int) -> dict[str, Any]:
        with self.use(installed, adapter=adapter, context=context):
            pass
        return self.status()

    def unload(self, *, timeout: float | None = None) -> bool:
        """Unload the model, waiting for the request that uses it for up to ``timeout`` (default
        ``wait_seconds``)."""
        if not self._lock.acquire(timeout=self.wait_seconds if timeout is None else timeout):
            raise Busy("the model is in use; try again when the current answer is finished")
        try:
            had = self._current is not None
            self._unload_locked()
            return had
        finally:
            self._lock.release()

    def _idle_for(self) -> float | None:
        """Seconds the loaded model has gone unused, or None if it may not be unloaded now (call with ``_state``)."""
        if self._current is None or self.waiting:
            return None
        return self._clock() - self._last_used

    def unload_if_idle(self) -> bool:
        """Unload the model if nobody has used it for ``idle_unload_seconds``; True if it was unloaded.

        Never waits: a model that a request is using, or that requests are waiting for, stays loaded."""
        if self.idle_unload_seconds <= 0:
            return False
        with self._state:
            idle = self._idle_for()
        if idle is None or idle < self.idle_unload_seconds:
            return False
        if not self._lock.acquire(blocking=False):
            return False  # a request is using it
        try:
            with self._state:  # look again: a request may have finished or started waiting meanwhile
                idle = self._idle_for()
            if idle is None or idle < self.idle_unload_seconds:
                return False
            self._unload_locked(reason="idle", idle_seconds=round(idle))
            return True
        finally:
            self._lock.release()

    def watch_idle(self, stop: threading.Event, interval: float | None = None) -> None:
        """Run :meth:`unload_if_idle` every ``interval`` seconds until ``stop`` is set (the server's thread)."""
        if self.idle_unload_seconds <= 0:
            return
        period = interval if interval is not None else min(60.0, max(5.0, self.idle_unload_seconds / 10))
        while not stop.wait(period):
            try:
                self.unload_if_idle()
            except Exception as exc:  # noqa: BLE001 - the server keeps running; the error is audited
                with contextlib.suppress(Exception):
                    self.on_event("idle_unload_failed", error=str(exc)[:300])
