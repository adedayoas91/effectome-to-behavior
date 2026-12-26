"""Run independent discovery windows in an optional process pool."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import repeat
from multiprocessing import get_context
from typing import Any, TypeVar

from threadpoolctl import threadpool_limits

T = TypeVar("T")
_POOL: ContextVar[tuple[ProcessPoolExecutor, int] | None] = ContextVar("window_pool", default=None)


@contextmanager
def connectivity_window_workers(workers: int) -> Iterator[None]:
    """Keep window fits in order and cap numerical threads within each process."""
    if type(workers) is not int or workers < 1:
        raise ValueError("WORKERS must be a positive integer.")
    with threadpool_limits(limits=1):
        if workers == 1:
            yield
            return
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            token = _POOL.set((pool, workers))
            try:
                yield
            except KeyboardInterrupt:
                pool.terminate_workers()
                raise
            finally:
                _POOL.reset(token)


def window_worker_count() -> int:
    active = _POOL.get()
    return 1 if active is None else active[1]


def _fit_window(function: Callable[..., T], *args: Any) -> T:
    with threadpool_limits(limits=1):
        return function(*args)


def map_windows(function: Callable[..., T], *iterables: Iterable[Any]) -> Iterator[T]:
    """Map importable fit functions over independent windows in input order."""
    active = _POOL.get()
    if active is None:
        return map(function, *iterables)
    pool, workers = active
    return pool.map(_fit_window, repeat(function), *iterables, buffersize=workers)
