"""Measure and log how long a block of code takes."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Timing:
    ms: float = 0.0


@contextmanager
def timed(label: str, logger: logging.Logger | None = None) -> Iterator[Timing]:
    """Time a block: `with timed("predict", log) as t: ...`, then read `t.ms`."""
    timing = Timing()
    start = time.perf_counter()
    try:
        yield timing
    finally:
        timing.ms = (time.perf_counter() - start) * 1000
        if logger:
            logger.info("%s took %.1f ms", label, timing.ms)
