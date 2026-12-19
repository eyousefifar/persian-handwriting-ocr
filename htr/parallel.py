"""Run a function over many items in worker processes, with a progress bar."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from typing import TypeVar

from tqdm import tqdm

T = TypeVar("T")


def map_pool(fn: Callable[[T], object], items: Iterable[T], workers: int, desc: str, log=None) -> list:
    """`fn(item)` for every item; the results come back in input order.

    Up to `workers` processes run at a time (a plain loop when it is 1). A tqdm bar on stderr shows progress,
    and `log`, when given, gets a line about every tenth of the items so the log file shows how far a run got."""
    items = list(items)
    every = max(1, len(items) // 10)

    def ticked(results):
        for done, result in enumerate(results, 1):
            if log and (done % every == 0 or done == len(items)):
                log(f"{desc}: {done}/{len(items)}")
            yield result

    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(multiprocessing.Pool(workers))
            results = pool.imap(fn, items, chunksize=max(1, len(items) // (workers * 8)))
        else:
            results = map(fn, items)
        return list(tqdm(ticked(results), total=len(items), desc=desc))
