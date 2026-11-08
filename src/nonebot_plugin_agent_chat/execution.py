"""Cancellation-aware safety deadlines and model-progress idle detection."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TypeVar

from .errors import ProviderTimeoutError

T = TypeVar("T")


@dataclass
class RunDeadline:
    timed_out: bool = False
    cancelled: bool = False


_current_deadline: ContextVar[RunDeadline | None] = ContextVar(
    "agent_chat_run_deadline", default=None
)


def run_timed_out() -> bool:
    state = _current_deadline.get()
    return state is not None and state.timed_out and not state.cancelled


async def run_with_timeout(
    operation: Callable[[], Awaitable[T]],
    seconds: float,
    *,
    error_type: str = "run_timeout",
) -> T:
    """Distinguish deadline cancellation from a user cancelling the parent.

    A runner can convert *only* our timeout into a partial answer. External
    cancellation always cancels and drains the child, even if it returns a
    partial result during the race. Zero disables the wall-clock deadline.
    """

    state = RunDeadline()
    token = _current_deadline.set(state)
    task = asyncio.ensure_future(operation())
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds if seconds > 0 else None)
        if not done:
            state.timed_out = True
            task.cancel()
            # wait() does not propagate the child's cancellation. A parent
            # cancellation here still reaches the separate external-cancel path.
            await asyncio.wait({task})
        if task.cancelled() and state.timed_out:
            raise ProviderTimeoutError("Run timeout", error_type=error_type)
        return task.result()
    except asyncio.CancelledError:
        state.cancelled = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
        _current_deadline.reset(token)


class ModelProgress:
    """Watch real model progress, not network reads or keepalive events."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.last_progress = time.monotonic()
        self._phases: dict[str, set[str]] = {}

    def advance(self) -> None:
        self.last_progress = time.monotonic()

    def phase(self, key: str, value: str) -> None:
        seen = self._phases.setdefault(key, set())
        if value and value not in seen:
            seen.add(value)
            self.advance()

    async def run(self, operation: Callable[[], Awaitable[T]]) -> T:
        self.last_progress = time.monotonic()
        task = asyncio.ensure_future(operation())
        try:
            while True:
                remaining = self.seconds - (time.monotonic() - self.last_progress)
                done, _ = await asyncio.wait({task}, timeout=max(0, remaining))
                if done:
                    return await task
                if time.monotonic() - self.last_progress >= self.seconds:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise ProviderTimeoutError(
                        "Model made no progress", error_type="request_timeout"
                    )
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
