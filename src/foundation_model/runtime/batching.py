"""Request batching: run concurrent compatible requests as one batched decode.

:class:`BatchScheduler` is static (request-level) batching: a worker thread collects
requests for up to ``max_wait_ms``, groups them by :meth:`GenerationConfig.batch_key`,
sorts each group by prompt length (less padding) and decodes each group with one
:meth:`GenerationEngine.generate_batch` call.  Results resolve per-request futures.
Each row's output depends only on its own prompt and config (per-row RNG), so batching
never changes results beyond floating-point rounding.

Continuous (iteration-level) batching — admitting new requests into a running batch — is
NOT IMPLEMENTED; :class:`~foundation_model.generation.engine.DecodeSession` is the
building block it would extend.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from foundation_model.core.errors import ResourceLimitError
from foundation_model.generation.config import GenerationConfig


@dataclass
class _Request:
    prompt_ids: list[int]
    config: GenerationConfig
    future: Future[Any] = field(default_factory=Future)


class BatchScheduler:
    def __init__(
        self,
        engine: Any,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
        max_queue: int = 256,
        lock: threading.Lock | None = None,
    ) -> None:
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait_ms / 1000.0
        self._queue: queue.Queue[_Request | None] = queue.Queue(maxsize=max_queue)
        self._lock = lock or threading.Lock()
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self.batches_run = 0

    def start(self) -> BatchScheduler:
        if self._thread is None:
            self._thread = threading.Thread(target=self._worker, name="fm-batch-scheduler", daemon=True)
            self._thread.start()
        return self

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stopping.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def submit(self, prompt_ids: Sequence[int], config: GenerationConfig) -> Future[Any]:
        if self._stopping.is_set():
            raise RuntimeError("scheduler is shut down")
        request = _Request(list(prompt_ids), config.validate())
        try:
            self._queue.put_nowait(request)
        except queue.Full as exc:
            raise ResourceLimitError("generation queue is full; try again later") from exc
        return request.future

    def _collect(self) -> list[_Request]:
        first = self._queue.get()
        if first is None:
            return []
        batch = [first]
        deadline = time.monotonic() + self.max_wait
        while len(batch) < self.max_batch_size * 4:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if item is None:
                self._stopping.set()
                break
            batch.append(item)
        return batch

    def _worker(self) -> None:
        while not self._stopping.is_set():
            requests = self._collect()
            if not requests:
                continue
            groups: dict[tuple[Any, ...], list[_Request]] = defaultdict(list)
            for request in requests:
                groups[request.config.batch_key()].append(request)
            for group in groups.values():
                group.sort(key=lambda r: len(r.prompt_ids))
                for start in range(0, len(group), self.max_batch_size):
                    self._run(group[start : start + self.max_batch_size])
        # fail whatever is still queued
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None and not item.future.done():
                item.future.set_exception(RuntimeError("scheduler shut down before the request ran"))

    def _run(self, chunk: list[_Request]) -> None:
        live = [r for r in chunk if r.future.set_running_or_notify_cancel()]
        if not live:
            return
        try:
            with self._lock:
                results = self.engine.generate_batch([r.prompt_ids for r in live], [r.config for r in live])
            self.batches_run += 1
        except Exception as exc:  # noqa: BLE001 - delivered to every waiting caller
            for request in live:
                request.future.set_exception(exc)
            return
        except BaseException as exc:  # interpreter exit: fail the callers, then propagate
            for request in live:
                request.future.set_exception(exc)
            raise
        for request, result in zip(live, results, strict=True):
            request.future.set_result(result)
