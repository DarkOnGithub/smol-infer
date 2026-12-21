from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smol_infer.engine.generation.scheduler import ForwardKind


@dataclass(frozen=True, slots=True)
class CacheRecord:
    """Cache state right after one forward's reservations.

    Tuples have one entry per cache group. ``reserve_duration`` is host time;
    ``obligations`` are the blocks promised to admitted requests.
    """

    reserve_duration: float
    blocks_allocated: tuple[int, ...]
    group_usage: tuple[int, ...]
    obligations: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ForwardRecord:
    """One retired forward. Times are ``perf_counter`` seconds.

    ``duration`` spans submission to retirement, including reservation, input
    packing, and any delay before the host polls. ``execution_duration`` covers
    only the model and sampler, and is ``None`` when they raised.
    """

    kind: ForwardKind
    request_ids: tuple[str, ...]
    token_counts: tuple[int, ...]
    submitted_at: float
    retired_at: float
    execution_duration: float | None
    cache: CacheRecord
    succeeded: bool

    @property
    def request_count(self) -> int:
        return len(self.request_ids)

    @property
    def token_count(self) -> int:
        return sum(self.token_counts)

    @property
    def duration(self) -> float:
        return self.retired_at - self.submitted_at


@dataclass(slots=True)
class Telemetry:
    """Unbounded history of one engine's forwards; clear ``forwards`` to reset."""

    forwards: list[ForwardRecord] = field(default_factory=list)

    @property
    def peak_group_usage(self) -> tuple[int, ...]:
        """Most blocks allocated at once per cache group; empty without records."""
        return tuple(map(max, zip(*(r.cache.group_usage for r in self.forwards))))

    @property
    def peak_obligations(self) -> tuple[int, ...]:
        """Most blocks promised at once per cache group; empty without records."""
        return tuple(map(max, zip(*(r.cache.obligations for r in self.forwards))))
