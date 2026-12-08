"""Parallel map over processes, falling back to threads where the platform forbids
process pools (e.g. confined environments without POSIX semaphores)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_PROCESS_POOL_OK: bool | None = None


def parallel_map(fn: Callable[[T], R], items: Iterable[T], workers: int, log: list[str] | None = None,
                 initializer: Callable[..., Any] | None = None, initargs: tuple = ()) -> list[R]:
    """`initializer(*initargs)` sets up per-worker state. Worker processes never inherit the
    parent's module globals: since Python 3.14 the default start method on Linux is forkserver."""
    global _PROCESS_POOL_OK
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        if initializer is not None:
            initializer(*initargs)
        return [fn(a) for a in items]
    if _PROCESS_POOL_OK is not False:
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=initargs) as ex:
                out = list(ex.map(fn, items, chunksize=1))
            _PROCESS_POOL_OK = True
            return out
        except (PermissionError, OSError, NotImplementedError) as e:
            _PROCESS_POOL_OK = False
            if log is not None:
                log.append(f"process pool unavailable ({e}); using threads")
    if initializer is not None:
        initializer(*initargs)      # threads share this process's globals
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))
