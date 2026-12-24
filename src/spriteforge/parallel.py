"""Image work on more than one core. Pillow and NumPy let other threads run while they compute."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

A = TypeVar("A")
B = TypeVar("B")


def spread(work: Callable[[A], B], items: Iterable[A]) -> list[B]:
    """``map``, a few at a time and in order."""
    if sys.platform == "emscripten":  # Python inside a browser has no threads
        return [work(item) for item in items]
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, items))
