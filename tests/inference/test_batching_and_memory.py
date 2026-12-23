"""Batch scheduling and out-of-memory handling on the random-weight ``debug`` model.

Nothing here trains: the model only runs forward passes.  Out-of-memory conditions are
simulated by replacing the model's ``forward`` with a function that raises.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

from foundation_model.core.errors import GenerationMemoryError, ResourceLimitError  # noqa: E402
from foundation_model.generation.config import GenerationConfig  # noqa: E402
from foundation_model.generation.engine import GenerationEngine, is_out_of_memory  # noqa: E402
from foundation_model.runtime.batching import BatchScheduler  # noqa: E402
from foundation_model.runtime.inference import InferenceRuntime  # noqa: E402
from foundation_model.serving.app import create_app  # noqa: E402

GREEDY = GenerationConfig(do_sample=False, max_new_tokens=6)
CPU_OOM = "[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: can't allocate memory: you tried to allocate 1099511627776 bytes"


@pytest.fixture(scope="module")
def runtime() -> InferenceRuntime:
    return InferenceRuntime.random_init("debug", seed=0)


@pytest.fixture(scope="module")
def engine(runtime: InferenceRuntime) -> GenerationEngine:
    return runtime.backend.engine  # type: ignore[union-attr]


def _prompts(engine: GenerationEngine) -> list[list[int]]:
    return [engine.tokenizer.encode(t) for t in ("Hi", "Hello there", "A")]


# --------------------------------------------------------------------------- batching
def test_scheduler_batches_requests_and_matches_individual_generation(engine: GenerationEngine) -> None:
    prompts = _prompts(engine)
    expected = [engine.generate(p, GREEDY).token_ids for p in prompts]
    scheduler = BatchScheduler(engine, max_batch_size=4, max_wait_ms=200).start()
    try:
        futures = [scheduler.submit(p, GREEDY) for p in prompts]
        results = [f.result(timeout=120) for f in futures]
    finally:
        scheduler.shutdown()
    assert [r.token_ids for r in results] == expected  # batching (left padding) does not change greedy output
    assert 1 <= scheduler.batches_run <= len(prompts)
    with pytest.raises(RuntimeError, match="shut down"):
        scheduler.submit(prompts[0], GREEDY)


def test_scheduler_queue_limit(engine: GenerationEngine) -> None:
    scheduler = BatchScheduler(engine, max_queue=1)  # never started, so nothing drains the queue
    scheduler.submit(_prompts(engine)[0], GREEDY)
    with pytest.raises(ResourceLimitError, match="queue is full"):
        scheduler.submit(_prompts(engine)[0], GREEDY)
    scheduler.shutdown()


def test_scheduler_delivers_engine_errors_to_every_caller(engine: GenerationEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("engine failed")

    monkeypatch.setattr(engine, "generate_batch", fail)
    scheduler = BatchScheduler(engine, max_wait_ms=100).start()
    try:
        futures = [scheduler.submit(p, GREEDY) for p in _prompts(engine)]
        for future in futures:
            with pytest.raises(RuntimeError, match="engine failed"):
                future.result(timeout=60)
    finally:
        scheduler.shutdown()


# --------------------------------------------------------------------------- memory errors
@pytest.mark.parametrize("exc", [MemoryError(), RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
                                 RuntimeError(CPU_OOM)])
def test_out_of_memory_errors_are_recognised(exc: BaseException) -> None:
    assert is_out_of_memory(exc)


def test_other_errors_are_not_mistaken_for_out_of_memory() -> None:
    assert not is_out_of_memory(RuntimeError("mat1 and mat2 shapes cannot be multiplied"))
    assert not is_out_of_memory(ValueError("out of memory"))
    if hasattr(torch, "OutOfMemoryError"):
        assert is_out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))


def test_out_of_memory_during_generation_is_a_clear_recoverable_error(
    engine: GenerationEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = engine.tokenizer.encode("Hello")
    expected = engine.generate(prompt, GREEDY).token_ids

    def oom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(CPU_OOM)

    monkeypatch.setattr(engine.model, "forward", oom)
    with pytest.raises(GenerationMemoryError, match="reduce the batch size"):
        engine.generate(prompt, GREEDY)
    monkeypatch.undo()
    assert engine.generate(prompt, GREEDY).token_ids == expected  # the engine still works afterwards


def test_api_reports_out_of_memory_as_503(runtime: InferenceRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(create_app(runtime), base_url="http://localhost")

    def oom(*_args: object, **_kwargs: object) -> None:
        raise MemoryError()

    monkeypatch.setattr(runtime.backend.engine.model, "forward", oom)  # type: ignore[union-attr]
    response = client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 4})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "out_of_memory"
    monkeypatch.undo()
    assert client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 4}).status_code == 200
