"""Give back the memory of checkpoint pages that this process no longer reads.

On the CPU, checkpoint tensors are views of a private memory map of the file
(:func:`foundation_model.interop.safetensors_format.load_file`).  A page that was read stays
resident, and counts in the process's memory, until the kernel needs the room.  When a layer
keeps its weight in another form as well (an int4 layer's packed kernel layout), the mapped
pages of the stored form are no longer read, and :func:`release_file_pages` drops them at once.
Reading the tensor afterwards still works: the kernel reads those pages from the file again.

Only a tensor that lies within one private mapping of a regular file is touched, as
``/proc/self/maps`` shows it at the time of the call, and only the whole pages inside it.
Anything else is left alone: dropping pages of ordinary (anonymous) memory would replace their
contents with zeros.  A page written through a private file mapping holds a private copy, which
dropping would undo, so nothing is released when ``/proc/self/pagemap`` shows such a page in the
range, or cannot be read.  Release only tensors that nothing writes, such as loaded weights.
Linux only; elsewhere nothing is released.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import mmap
import os
import sys
from collections.abc import Callable

import numpy as np
import torch

__all__ = ["file_mapping_of", "pages_unwritten", "release_file_pages", "resident_bytes"]


@functools.lru_cache(maxsize=1)
def _madvise() -> Callable[[int, int, int], int] | None:
    if not sys.platform.startswith("linux") or not hasattr(mmap, "MADV_DONTNEED"):
        return None
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
        call = libc.madvise
    except (OSError, AttributeError):
        return None
    call.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    call.restype = ctypes.c_int
    return call  # type: ignore[no-any-return]


def file_mapping_of(start: int, end: int) -> str | None:
    """The regular file whose private mapping holds the bytes ``[start, end)``, or None."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                fields = line.split(maxsplit=5)
                low, _, high = fields[0].partition("-")
                if not int(low, 16) <= start < int(high, 16):
                    continue
                path = fields[5].strip() if len(fields) == 6 else ""
                private = len(fields[1]) == 4 and fields[1][3] == "p"
                if (end <= int(high, 16) and private and path.startswith("/") and not path.startswith("/dev/")
                        and not path.endswith("(deleted)") and os.path.isfile(path)):
                    return path
                return None
    except (OSError, ValueError, IndexError):
        return None
    return None


_PRESENT, _SWAPPED, _FILE_PAGE = 1 << 63, 1 << 62, 1 << 61  # /proc/self/pagemap entry bits


def _pagemap(first: int, last: int) -> np.ndarray | None:
    """The ``/proc/self/pagemap`` entries of the pages of ``[first, last)`` (page-aligned), or None."""
    page = mmap.PAGESIZE
    count = (last - first) // page
    try:
        with open("/proc/self/pagemap", "rb") as handle:
            handle.seek(first // page * 8)
            data = handle.read(count * 8)
    except (OSError, OverflowError, ValueError):
        return None
    return np.frombuffer(data, dtype="<u8") if len(data) == count * 8 else None


def resident_bytes(tensor: torch.Tensor) -> int | None:
    """The memory this process holds of the pages ``tensor`` lies on (None where it cannot tell)."""
    if tensor.device.type != "cpu" or tensor.numel() == 0 or not sys.platform.startswith("linux"):
        return None
    page = mmap.PAGESIZE
    start = tensor.data_ptr()
    end = start + tensor.numel() * tensor.element_size()
    entries = _pagemap(start // page * page, -(-end // page) * page)
    return None if entries is None else int(((entries & _PRESENT) != 0).sum()) * page


def pages_unwritten(first: int, last: int) -> bool:
    """Whether no page of ``[first, last)`` (page-aligned addresses) holds a private, written copy.

    A present page must be a page of the file; a swapped-out page is a written one."""
    entries = _pagemap(first, last)
    if entries is None:
        return False
    present = (entries & _PRESENT) != 0
    return not bool(((entries & _SWAPPED) != 0).any()) and bool(((entries[present] & _FILE_PAGE) != 0).all())


def release_file_pages(tensor: torch.Tensor) -> int:
    """Drop this process's resident pages of ``tensor`` if it is a view of a checkpoint file.

    Returns the number of bytes released: 0 when nothing was (another kind of memory, a range
    with a written page, a tensor smaller than a page, or a system without ``madvise``)."""
    madvise = _madvise()
    if madvise is None or tensor.device.type != "cpu" or tensor.numel() == 0 or not tensor.is_contiguous():
        return 0
    start = tensor.data_ptr()
    end = start + tensor.numel() * tensor.element_size()
    page = mmap.PAGESIZE
    first, last = -(-start // page) * page, end // page * page
    if last <= first or file_mapping_of(start, end) is None or not pages_unwritten(first, last):
        return 0
    if madvise(first, last - first, mmap.MADV_DONTNEED) != 0:
        return 0
    return last - first
