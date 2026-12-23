"""Test-suite safety harness.

Guarantees for every test session:

* all five safety flags are removed from the environment (locked) and ``FM_TEST_MODE=1``;
* outbound network connections to anything but loopback raise;
* any optimizer ``step()`` raises (tests may build optimizers, never update weights);
* at the end, no training run was started (``training_runs_started() == 0``).
"""

from __future__ import annotations

import ipaddress
import os
import socket

import pytest

from foundation_model.core.flags import FLAG_NAMES

for _flag in FLAG_NAMES:
    os.environ.pop(_flag, None)
os.environ["FM_TEST_MODE"] = "1"
os.environ.pop("FM_API_KEY", None)


def _is_loopback(address: object) -> bool:
    if isinstance(address, tuple) and address:
        host = address[0]
    else:
        return True  # AF_UNIX paths etc.
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_create_connection = socket.create_connection


def _guarded_connect(self: socket.socket, address: object) -> None:
    if not _is_loopback(address):
        raise RuntimeError(f"network access is blocked during tests (attempted {address!r})")
    return _real_connect(self, address)  # type: ignore[arg-type]


def _guarded_connect_ex(self: socket.socket, address: object) -> int:
    if not _is_loopback(address):
        raise RuntimeError(f"network access is blocked during tests (attempted {address!r})")
    return _real_connect_ex(self, address)  # type: ignore[arg-type]


def _guarded_create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
    if not _is_loopback(address):
        raise RuntimeError(f"network access is blocked during tests (attempted {address!r})")
    return _real_create_connection(address, *args, **kwargs)


socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
socket.create_connection = _guarded_create_connection  # type: ignore[assignment]


def _block_optimizer_steps() -> None:
    try:
        import torch
    except ImportError:
        return

    def refuse(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("optimizer steps are forbidden in the test suite (no training)")

    for value in vars(torch.optim).values():
        if isinstance(value, type) and issubclass(value, torch.optim.Optimizer):
            value.step = refuse  # type: ignore[method-assign]
    torch.optim.Optimizer.step = refuse  # type: ignore[method-assign]


_block_optimizer_steps()


@pytest.fixture(autouse=True)
def _locked_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in FLAG_NAMES:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("FM_TEST_MODE", "1")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    from foundation_model.training.approval import training_runs_started

    started = training_runs_started()
    if started:
        raise RuntimeError(f"{started} training run(s) were started during the test session")


@pytest.fixture
def force_tokens():  # type: ignore[no-untyped-def]
    """Context-manager factory that scripts a model's output for deterministic tests.

    ``with force_tokens(model, ids):`` makes the k-th LM-head call rank ``ids[k]`` first
    (later calls are left alone).  This replaces "a trained model would say X" in tests of
    decoding mechanics — nothing is trained.
    """
    from contextlib import contextmanager

    @contextmanager
    def _force(model, token_ids):  # type: ignore[no-untyped-def]
        calls = [0]

        def hook(_module, _inputs, output):  # type: ignore[no-untyped-def]
            index = calls[0]
            calls[0] += 1
            if index >= len(token_ids):
                return output
            forced = output.clone()
            forced[..., -1, token_ids[index]] = 1e4
            return forced

        handle = model.lm_head.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    return _force
