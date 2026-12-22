from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smol_infer.engine.generation.scheduler import ForwardKind


@dataclass(frozen=True, slots=True)
class HostTimes:
    """Host seconds the engine spent in each phase of one forward.

    ``schedule`` is admission and planning, charged to a round's first forward.
    ``prepare`` packs inputs and builds the cache context. ``dispatch`` runs the
    model and sampler: launch time on an accelerator, compute time on CPU.
    ``wait`` is time blocked on the device at retirement, and ``commit`` advances
    requests and publishes tokens. With blocking retirement, a ``wait`` that is
    small beside ``dispatch`` means the host, not the device, limited the forward.
    """

    schedule: float
    reserve: float
    prepare: float
    dispatch: float
    wait: float
    commit: float


@dataclass(frozen=True, slots=True)
class CacheRecord:
    """Cache state right after one forward's reservations.

    Tuples have one entry per cache group. ``obligations`` are the blocks
    promised to admitted requests.
    """

    blocks_allocated: tuple[int, ...]
    group_usage: tuple[int, ...]
    obligations: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ForwardRecord:
    """One retired forward. Times are ``perf_counter`` seconds.

    ``duration`` spans submission to retirement, including reservation, input
    packing, and any delay before the host polls. ``execution_duration`` covers
    only the model and sampler, and is ``None`` when they raised. On an
    accelerator it is measured on the device stream, so it includes time the
    device idles while the host is still launching; it is not device busy time.
    ``host`` splits the engine's host time by phase.
    """

    kind: ForwardKind
    request_ids: tuple[str, ...]
    token_counts: tuple[int, ...]
    submitted_at: float
    retired_at: float
    execution_duration: float | None
    host: HostTimes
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
