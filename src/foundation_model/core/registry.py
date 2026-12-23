"""A small, typed name -> object registry used for pluggable components.

Registries exist for attention backends, normalization layers, feed-forward variants,
tokenizer types and benchmark tasks, so new research variants can be added without editing
the code that consumes them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar, overload

T = TypeVar("T")


class Registry(Generic[T]):
    """Maps unique, case-sensitive names to objects (usually classes or factories)."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    @overload
    def register(self, name: str) -> Callable[[T], T]: ...

    @overload
    def register(self, name: str, obj: T, *, override: bool = ...) -> T: ...

    def register(self, name: str, obj: T | None = None, *, override: bool = False) -> T | Callable[[T], T]:
        """Register ``obj`` under ``name``; usable directly or as a decorator."""
        if not name or not isinstance(name, str):
            raise ValueError(f"{self.kind} registry: name must be a non-empty string")

        def _add(item: T) -> T:
            if name in self._items and not override:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = item
            return item

        if obj is None:
            return _add
        return _add(obj)

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items)}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Registry(kind={self.kind!r}, items={self.names()})"
