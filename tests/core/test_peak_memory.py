"""A new peak memory mark for one stretch of work, without losing the process's own peak."""

from __future__ import annotations

import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")

from foundation_model.core import device  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only: /proc/self/clear_refs")

MIB = 2**20


def test_a_reset_starts_a_new_peak_and_the_process_keeps_its_own() -> None:
    block = np.ones(256 * MIB, dtype=np.uint8)  # written to, so resident
    del block
    peak = device.peak_memory_bytes()
    assert peak is not None
    assert device.reset_peak_memory() is True
    since = device.peak_memory_since_reset()
    assert since is not None and since < peak - 200 * MIB  # the freed block is not in the new mark
    assert (device.peak_memory_bytes() or 0) >= peak  # nor lost from the process's peak
    block = np.ones(128 * MIB, dtype=np.uint8)
    del block
    after = device.peak_memory_since_reset()
    assert after is not None and after >= since + 100 * MIB  # the new mark counts what came after
    assert (device.peak_memory_bytes() or 0) >= max(peak, after)


def test_the_peak_is_the_process_own_not_that_of_the_program_that_started_it() -> None:
    held = np.ones(512 * MIB, dtype=np.uint8)  # the parent holds 512 MiB while the child runs
    child = ("from foundation_model.core.device import peak_memory_bytes; print(peak_memory_bytes())")
    out = subprocess.run([sys.executable, "-c", child], check=True, capture_output=True, text=True,
                         env={"PYTHONPATH": ":".join(p for p in sys.path if p)})
    del held
    assert int(out.stdout) < 256 * MIB  # getrusage alone would say more than 512 MiB here
