"""Records what the agent did for one message, and how long each step took.

    with trace() as steps:
        with step("Search") as s:
            s["detail"] = "3 facts found"

The steps go back with the answer so the page can show them. The server log gets
only step names and times, never what the person typed.
"""
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar

log = logging.getLogger("paddy")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
_steps = ContextVar("steps", default=None)  # each message has its own list, even when two arrive together


@contextmanager
def trace():
    steps, start = [], time.perf_counter()
    token = _steps.set(steps)
    try:
        yield steps
    finally:
        _steps.reset(token)
        total = round((time.perf_counter() - start) * 1000)
        log.info("trace %d ms | %s", total, " | ".join(f"{s['step']} {s['ms']}" for s in steps))


@contextmanager
def step(name, detail=""):
    entry, start = {"step": name, "detail": detail, "ms": 0}, time.perf_counter()
    try:
        yield entry
    except Exception as error:
        entry["detail"] = f"failed: {type(error).__name__}"
        raise
    finally:
        entry["ms"] = round((time.perf_counter() - start) * 1000)
        steps = _steps.get()
        if steps is not None:
            steps.append(entry)
