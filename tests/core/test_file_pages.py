"""Giving back the memory of checkpoint pages: only clean pages of a private file mapping."""

from __future__ import annotations

import mmap
import os
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from foundation_model.core.file_pages import release_file_pages, resident_bytes  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only: madvise and pagemap")

PAGE = mmap.PAGESIZE


@pytest.fixture
def mapped(tmp_path):  # type: ignore[no-untyped-def]
    """A tensor of 40 pages mapped from a file the way checkpoints are (a private, copy-on-write map)."""
    path = tmp_path / "weights.bin"
    path.write_bytes(os.urandom(64 * PAGE))
    view = np.memmap(path, dtype=np.uint8, mode="c")
    tensor = torch.from_numpy(view[PAGE:PAGE + 40 * PAGE])
    if resident_bytes(tensor) is None:
        pytest.skip("this system does not show the page map")
    return tensor, path.read_bytes()[PAGE:PAGE + 40 * PAGE]


def test_released_pages_leave_memory_and_read_back_from_the_file(mapped) -> None:  # type: ignore[no-untyped-def]
    tensor, content = mapped
    assert bytes(tensor.numpy()) == content  # reading makes every page resident
    assert resident_bytes(tensor) == 40 * PAGE
    assert release_file_pages(tensor) == 40 * PAGE
    assert resident_bytes(tensor) == 0
    assert bytes(tensor.numpy()) == content  # read again from the file


def test_only_whole_pages_inside_the_tensor_are_released(mapped) -> None:  # type: ignore[no-untyped-def]
    tensor, content = mapped
    part = tensor[100:100 + 3 * PAGE]  # starts and ends inside a page
    assert bytes(tensor.numpy()) == content
    assert release_file_pages(part) == 2 * PAGE
    assert resident_bytes(tensor) == 38 * PAGE
    assert release_file_pages(tensor[10:PAGE - 10]) == 0  # less than a page


def test_a_written_page_keeps_every_page(mapped) -> None:  # type: ignore[no-untyped-def]
    tensor, content = mapped
    tensor[5 * PAGE] = (int(tensor[5 * PAGE]) + 1) % 256  # a private copy of that page now
    changed = bytes(tensor.numpy())
    assert release_file_pages(tensor) == 0
    assert bytes(tensor.numpy()) == changed != content


def test_ordinary_memory_is_never_released() -> None:
    tensor = torch.full((64 * PAGE,), 7, dtype=torch.uint8)
    assert release_file_pages(tensor) == 0
    assert bool((tensor == 7).all())
    shared = torch.from_numpy(np.frombuffer(mmap.mmap(-1, 8 * PAGE), dtype=np.uint8))  # anonymous, not a file
    shared[:] = 3
    assert release_file_pages(shared) == 0 and bool((shared == 3).all())
