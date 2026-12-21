from __future__ import annotations

from time import perf_counter
from typing import Any, Self

import torch


class Timer:
    """Time one block: host clock without a stream, stream events with one.

    Leaving the block never waits for the device. With a stream, read
    :meth:`duration` only after the work submitted in the block has completed.
    A block that raises has no duration.
    """

    __slots__ = ("_finished", "_finished_at", "_started_at", "_stream")

    def __init__(self, stream: torch.Stream | None = None) -> None:
        self._stream = stream
        self._finished = False
        # Host seconds or stream events, depending on ``_stream``.
        self._started_at: Any = None
        self._finished_at: Any = None

    def __enter__(self) -> Self:
        self._started_at = self._mark()
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        # Recording after a failure could raise and hide the original error.
        if exc_type is None:
            self._finished_at = self._mark()
            self._finished = True

    def _mark(self) -> float | torch.Event:
        if self._stream is None:
            return perf_counter()
        event = torch.Event(device=self._stream.device, enable_timing=True)
        event.record(self._stream)
        return event

    def duration(self) -> float | None:
        """Seconds spent in the block, or ``None`` if it did not finish."""
        if not self._finished:
            return None
        if self._stream is None:
            return self._finished_at - self._started_at
        return self._started_at.elapsed_time(self._finished_at) / 1000.0
