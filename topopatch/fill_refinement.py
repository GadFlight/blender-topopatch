"""Operation-wide window for optional comparisons after a fill has a usable candidate."""
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from .analysis_engine import current_engine, using_native
from time import monotonic

started: ContextVar[float | None] = ContextVar('fill_refinement_started', default=None)


first_only: ContextVar[bool] = ContextVar('fill_first_valid', default=False)


def window_seconds(worst: float) -> float:
    return 2. if worst > 5. else 1.


def deadline(hard: float | None, worst: float = 1.) -> float | None:
    return window_deadline(hard, window_seconds(worst))


def window_deadline(hard: float | None, seconds: float) -> float | None:
    start = started.get()
    if start is None:
        return hard
    end = start if first_only.get() else start + seconds
    return end if hard is None else min(end, hard)


def finished(worst: float = 1.) -> bool:
    end = deadline(None,worst)
    return end is not None and monotonic() >= end


@contextmanager
def scope(responsive: bool, *, first_valid: bool = False) -> Generator[None]:
    previous = started.get()
    start = monotonic() if responsive else None
    engine = current_engine() if using_native() else None
    token = started.set(start)
    first_token = first_only.set(first_valid)
    try:
        if engine is not None:
            engine.set_fill_elapsed(None if start is None else 0., first_valid)
        yield
    finally:
        started.reset(token)
        first_only.reset(first_token)
        if engine is not None:
            engine.set_fill_elapsed(None if previous is None else monotonic()-previous, first_only.get())


@contextmanager
def fresh_scope() -> Generator[None]:
    with scope(started.get() is not None, first_valid=first_only.get()):
        yield
